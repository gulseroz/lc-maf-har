"""Temperature per available-sensor set, fitted on validation data with the same modalities removed.

usage: python calibrate_available.py ROOT PATTERN [RUN_DIR]    e.g. . "wisdm_lc_maf_har_*_seed42" runs
"""
import gc, json, glob, sys, torch, numpy as np, pandas as pd
import lcmaf, train, train_sensorattn
from lcmaf import *
ROOT, D, PAT = sys.argv[1], train.DEV, sys.argv[2]; R = Path(__file__).parent; SRC = sys.argv[3] if len(sys.argv)>3 else 'runs'; O = R/('calib' if SRC=='runs' else 'calib_confirm'); O.mkdir(exist_ok=True)
for ds in [k for k in GROUPS if PAT.startswith(k)]:
    X,y,sub = load_data(ROOT,ds); T=train.TUNED[ds]; K=int(y.max()+1)
    for seed in [int(PAT[-2:])]:
        sp=subject_split(y,sub,seed); m,s=norm_stats(X,sp['train']); V,E=[torch.tensor((X[sp[k]]-m)/s,device=D) for k in('val','test')]; yv,ye=y[sp['val']],y[sp['test']]
        for f in sorted(glob.glob(str(R/SRC/(PAT+'.json')))):
            r=json.load(open(f)); n,v=r['model'],r['variant']
            if v=='base': continue
            out=O/(Path(f).stem+'.csv'); rows=[]
            if out.exists(): continue
            model=LCMAFHAR(GROUPS[ds],K,128,T['dropout'],T['md'],True,True,T['fusion'],5,T['kernel'],1) if n=='lc_maf_har' else train.BASE[n](X.shape[-1],K)
            model.load_state_dict(torch.load(f[:-4]+'pt',map_location='cpu')); model.to(D)
            cs=[(c,d) for c,d,_ in conditions(ds,m,s) if c.endswith('mean')]
            LV={c:(predict(model,V,ds,d),torch.mps.empty_cache())[0] for c,d in cs}; TP=fit_temperature(np.concatenate(list(LV.values())),np.tile(yv,len(cs)))
            for c,d in cs:
                L=predict(model,E,ds,d); torch.mps.empty_cache(); TA=fit_temperature(LV[c],yv); g=metrics(L,ye,r['temperature']); assert abs(g['ece']-r['results'][c]['ece_ts'])<2e-3,(f,c,g['ece'],r['results'][c]['ece_ts'])
                for k,t in [('complete',r['temperature']),('matched',TA),('pooled',TP)]: q=metrics(L,ye,t); rows.append(dict(ds=ds,model=n,var=v,seed=seed,cond=c,cal=k,T=t,ece=q['ece'],nll=q['nll'],acc90=q['acc90']))
            pd.DataFrame(rows).to_csv(out,index=False); del model; gc.collect(); torch.mps.empty_cache(); print(out.stem,flush=True)
        del V,E; gc.collect(); torch.mps.empty_cache()
