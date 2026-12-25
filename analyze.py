"""Compare modality-dropout baselines (runs/) with LC-MAF-HAR on the mean-filled single+pair removals."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
rows=[]
for f in glob.glob(str(Path(__file__).parent/'runs/*.json')):
    r=json.load(open(f)); c=[v for k,v in r['results'].items() if k!='clean' and k.endswith('mean')]; a=r['results']['clean']
    rows.append(dict(ds=r['dataset'],model=r['model'],var=r['variant'],seed=r['seed'],clean=a['macro_f1'],missing=np.mean([v['macro_f1'] for v in c]),
        ece_ts_clean=a['ece_ts'],ece_ts_missing=np.mean([v['ece_ts'] for v in c]),acc90_missing=np.mean([v['acc90_ts'] for v in c]),val=r['best_val']))
d=pd.DataFrame(rows).sort_values(['ds','var','model','seed']); d.to_csv(Path(__file__).parent/'new_runs_by_seed.csv',index=False)
ci=lambda x: stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5 if len(x)>1 else np.nan
g=d.groupby(['ds','var','model']); print(g.agg(n=('seed','size'),clean=('clean','mean'),clean_ci=('clean',ci),missing=('missing','mean'),missing_ci=('missing',ci),ece_c=('ece_ts_clean','mean'),ece_m=('ece_ts_missing','mean'),acc90_m=('acc90_missing','mean')).round(4).to_string())
out=[]
for ds in d.ds.unique():
    L=d[(d.ds==ds)&(d['var']=='tuned')].set_index('seed')
    for v in ['md','mdt']:
        for m in d[(d.ds==ds)&(d['var']==v)].model.unique():
            B=d[(d.ds==ds)&(d['var']==v)&(d.model==m)].set_index('seed')
            for k in ['clean','missing']:
                x=(L[k]-B[k]).dropna()
                if len(x)>=3: out.append((ds,v,m,k,len(x),x.mean(),ci(x),stats.ttest_1samp(x,0).pvalue))
if out:
    o=pd.DataFrame(out,columns='ds var model metric n diff ci p'.split()); i=np.argsort(o.p.values); h=np.empty(len(o)); run=0
    for r,j in enumerate(i): run=max(run,min(1,o.p[j]*(len(o)-r))); h[j]=run
    o['p_holm']=h; print(o.round(4).to_string()); o.to_csv(Path(__file__).parent/'new_paired_tests.csv',index=False)
