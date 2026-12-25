"""LC-MAF-HAR against sensor attention on the additional WISDM seeds 47-56 (paired and corrected resampled t-tests). Writes confirm_by_seed.csv and confirm_tests.json."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from lcmaf import load_data, subject_split
R=Path(__file__).parent; S=list(range(47,57)); rows=[]
for m,v in [('lc_maf_har','tuned'),('sensorattn','md')]:
    for s in S:
        r=json.load(open(R/f'runs_confirm/wisdm_{m}_{v}_seed{s}.json')); c={k:x for k,x in r['results'].items() if k!='clean' and k.endswith('mean')}; assert len(c)==10
        w=r['results']['pair_2_3_mean']; rows.append(dict(model=m,seed=s,clean=r['results']['clean']['macro_f1'],missing=np.mean([x['macro_f1'] for x in c.values()]),ece_clean=r['results']['clean']['ece_ts'],ece_missing=np.mean([x['ece_ts'] for x in c.values()]),acc90_missing=np.mean([x['acc90_ts'] for x in c.values()]),watch=w['macro_f1']))
d=pd.DataFrame(rows); d.to_csv(R/'confirm_by_seed.csv',index=False)
X,y,sub=load_data(R,'wisdm'); rat=[]
for s in S: sp=subject_split(y,sub,s); rat.append(len(y[sp['test']])/len(y[sp['train']]))
rho=float(np.mean(rat))
def test(z):
    z=np.asarray(z); n=len(z); sd=z.std(ddof=1); q=stats.t.ppf(.975,n-1); se=sd*(1/n+rho)**.5
    return dict(n=n,diff=z.mean(),ci=q*sd/n**.5,p=float(stats.ttest_1samp(z,0).pvalue),pos=int((z>0).sum()),neg=int((z<0).sum()),ci_nb=q*se,p_nb=float(2*stats.t.sf(abs(z.mean()/se),n-1)))
P=d.pivot(index='seed',columns='model'); out={'test_train_ratio':rho}
for k in ['missing','clean','ece_missing','acc90_missing','watch']: out[k]=test(P[k]['lc_maf_har']-P[k]['sensorattn'])
F=glob.glob(str(R/'calib_confirm/*.csv'))
if len(F)==20:
    c=pd.concat(map(pd.read_csv,F)); assert (c.groupby(['model','seed']).cond.nunique()==10).all(); g=c.groupby(['model','seed','cal'])[['ece','nll','acc90','T']].mean().unstack('cal'); g.columns=['_'.join(x) for x in g]; g.to_csv(R/'confirm_calib_by_seed.csv')
    for m in ['lc_maf_har','sensorattn']:
        for k in ['ece','nll']: out[f'calibration_{m}_{k}']=test(g.loc[m][k+'_matched']-g.loc[m][k+'_complete'])
    w=c[c.cond=='pair_2_3_mean'].groupby(['model','seed','cal'])[['ece','T']].mean().unstack('cal')
    for m in ['lc_maf_har','sensorattn']: out[f'calibration_{m}_watch']=test(w.loc[m]['ece']['matched']-w.loc[m]['ece']['complete'])
    print(g.groupby('model').mean().round(4).T.to_string()); print(w.groupby('model').mean().round(4).T.to_string())
json.dump(out,open(R/'confirm_tests.json','w'),indent=1,default=float)
print(d.groupby('model').mean().round(4).T.to_string()); print((P['missing']['lc_maf_har']-P['missing']['sensorattn']).round(4).tolist())
for k,v in out.items(): print(k,{a:round(b,5) for a,b in v.items()} if isinstance(v,dict) else v)
