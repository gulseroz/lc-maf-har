"""PAMAP2, leave one subject out. Holm over 20 tests, one calibration test. Writes pamap2_by_subject.csv, pamap2_tests.csv, pamap2_calib.json."""
import json, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R=Path(__file__).parent; rows=[]; cond=[]
for f in sorted(glob.glob(str(R/'runs_pamap2/*.json'))):
    r=json.load(open(f)); c={k:x for k,x in r['results'].items() if k!='clean' and k.endswith('mean') and not k.startswith('random')}; assert len(c)==21,(f,len(c)); a=r['results']['clean']
    M=lambda k:np.mean([x[k] for x in c.values()])
    rows.append(dict(model=r['model'],var=r['variant'],subject=r['seed']+90,clean=a['macro_f1'],missing=M('macro_f1'),single=np.mean([x['macro_f1'] for k,x in c.items() if k.startswith('single')]),pair=np.mean([x['macro_f1'] for k,x in c.items() if k.startswith('pair')]),ece_clean=a['ece_ts'],ece_missing=M('ece_ts'),acc=M('accuracy') if 'accuracy' in a else np.nan,acc90=M('acc90_ts')))
    cond+=[dict(model=r['model'],var=r['variant'],cond=k,f1=x['macro_f1']) for k,x in c.items()]
d=pd.DataFrame(rows); assert len(d)==88 and (d.groupby(['model','var']).size()==8).all(); d.to_csv(R/'pamap2_by_subject.csv',index=False)
ci=lambda x:stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
print(d.groupby(['var','model'])[['clean','missing','single','pair','ece_clean','ece_missing','acc','acc90']].mean().round(4).to_string()); print(d.groupby(['var','model'])[['clean','missing']].agg(ci).round(4).to_string())
L=d[d.model=='lc_maf_har'].set_index('subject'); out=[]
for v in ['md','mdt']:
    for m in ['cnn1d','tcn','lstm','transformer','sensorattn']:
        B=d[(d['var']==v)&(d.model==m)].set_index('subject')
        for k in ['clean','missing']: x=L[k]-B[k]; out.append((v,m,k,len(x),x.mean(),ci(x),stats.ttest_1samp(x,0).pvalue,(x>0).sum(),x.median(),x.drop(108).mean()))
o=pd.DataFrame(out,columns='var model metric n diff ci p wins median diff_without_108'.split()); i=np.argsort(o.p.values); h=np.empty(20); run=0
for r,j in enumerate(i): run=max(run,min(1,o.p[j]*(20-r))); h[j]=run
o['p_holm']=h; o.to_csv(R/'pamap2_tests.csv',index=False); print(o.round(4).to_string())
print(d.pivot_table(index='subject',columns=['var','model'],values='missing').round(3).to_string())
q=pd.DataFrame(cond).groupby(['cond','model','var']).f1.mean().unstack([1,2]); l=q[('lc_maf_har','tuned')]; b=q.drop(columns=[('lc_maf_har','tuned')]); print(pd.DataFrame(dict(LC=l,best=b.max(axis=1),who=b.idxmax(axis=1))).round(4).to_string())
F=glob.glob(str(R/'calib_pamap2/*.csv')); print('calibration files',len(F))
if len(F)==88:
    c=pd.concat(map(pd.read_csv,F)); assert (c.groupby(['model','var','seed']).cond.nunique()==21).all(); g=c.groupby(['model','var','seed','cal'])[['ece','nll','acc90','T']].mean().unstack('cal'); g.columns=['_'.join(x) for x in g.columns]; g.to_csv(R/'pamap2_calib_by_subject.csv'); print(g.groupby(level=[0,1]).mean().round(4).to_string())
    res={}
    for k in ['ece','nll']: z=g.loc[('lc_maf_har','tuned')]; z=z[k+'_matched']-z[k+'_complete']; res[k]=dict(diff=z.mean(),ci=ci(z),p=float(stats.ttest_1samp(z,0).pvalue),lower=int((z<0).sum()),n=8); print(k,res[k],z.round(4).tolist())
    G=g.ece_matched<g.ece_complete; print('individual models lower',G.sum(),'of',len(G)); json.dump(res,open(R/'pamap2_calib.json','w'),indent=1)
