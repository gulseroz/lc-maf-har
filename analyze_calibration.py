"""Matched and pooled temperatures against the complete-data temperature."""
import glob, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R=Path(__file__).parent; d=pd.concat(map(pd.read_csv,glob.glob(str(R/'calib/*.csv'))))
g=d.groupby(['ds','model','var','seed','cal'])[['ece','nll','acc90','T']].mean().unstack('cal')
print(g.groupby(level=[0,1,2]).mean().round(4).to_string()); p=[]
for ds in d.ds.unique():
    x=g.loc[(ds,'lc_maf_har','tuned')]; z=x['ece']['matched']-x['ece']['complete']; p.append((ds,len(z),z.mean(),stats.t.ppf(.975,len(z)-1)*z.std()/len(z)**.5,stats.ttest_1samp(z,0).pvalue,(z<0).sum()))
    print(ds,'seed differences ECE',z.round(4).tolist()); print(d[(d.ds==ds)&(d.model=='lc_maf_har')].groupby(['cond','cal'])[['ece','nll','T']].mean().unstack().round(3).to_string())
print(pd.DataFrame(p,columns='ds n diff ci p seeds_lower'.split()).round(5).to_string())
