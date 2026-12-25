"""PAMAP2 with leave-one-subject-out testing.

usage: python pamap2.py prepare ZIP | train MODEL FOLD VARIANT | calibrate PATTERN
FOLD 11-18 = test subject 101-108. No hyperparameter is tuned on this dataset.
"""
import sys, io, zipfile, numpy as np, pandas as pd
from pathlib import Path
R=Path(__file__).parent; NPZ=R/'data/pamap2_processed.npz'; ACT=[1,2,3,4,5,6,7,12,13,16,17,24]   # lying sitting standing walking running cycling nordic up down vacuum iron rope
COL=[b+o+i for b in (3,20,37) for o in (1,7) for i in range(3)]                                      # 0-based: unit start, +1 = 16 g accelerometer, +7 = gyroscope

def prepare(path):
    NPZ.parent.mkdir(exist_ok=True)
    z=zipfile.ZipFile(path); inner=[n for n in z.namelist() if n.lower().endswith('.zip')]
    if inner: z=zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    X,Y,S=[],[],[]; lost=0
    for s in range(101,109):
        n=[k for k in z.namelist() if k.endswith(f'Protocol/subject{s}.dat')]; assert len(n)==1,n
        d=pd.read_csv(z.open(n[0]),sep=' ',header=None,usecols=[0,1]+COL,dtype=np.float64); t,a=d[0].values,d[1].values.astype(int)
        cut=np.r_[0,np.flatnonzero((np.diff(a)!=0)|(np.diff(t)>.05))+1,len(a)]; c0=len(Y)
        for i,j in zip(cut[:-1],cut[1:]):
            if a[i] not in ACT: continue
            v=d[COL].iloc[i+1000:max(i+1000,j-1000)]
            if len(v)<256: continue
            na=v.isna(); f=v.interpolate(limit_area='inside').values
            for c in range(18):                                   # restore gaps longer than 25 samples
                q=na.values[:,c]; e=np.flatnonzero(np.diff(np.r_[0,q.astype(int),0]))
                for b0,b1 in zip(e[::2],e[1::2]):
                    if b1-b0>25: f[b0:b1,c]=np.nan
            f=f[:len(f)//2*2].reshape(-1,2,18).mean(1)
            for k in range(0,len(f)-127,64):
                w=f[k:k+128]
                if np.isnan(w).any(): lost+=1; continue
                X.append(w.astype(np.float32)); Y.append(ACT.index(a[i])); S.append(str(s))
        print(s,len(Y)-c0,'windows',np.bincount(Y[c0:],minlength=12).tolist(),flush=True)
    X=np.stack(X); print(X.shape,'discarded for gaps',lost,'channel mean',X.mean((0,1)).round(2),'sd',X.std((0,1)).round(2)); np.savez_compressed(NPZ,X=X,y=np.array(Y),subject_id=np.array(S))

def patch():
    import lcmaf, train, train_sensorattn
    from sklearn.metrics import f1_score
    lcmaf.GROUPS['pamap2']=[[3*i,3*i+1,3*i+2] for i in range(6)]; train.TUNED['pamap2']=train.TUNED['wisdm']; om=lcmaf.metrics
    def load(root,ds): z=np.load(NPZ); return z['X'],z['y'].astype(np.int64),z['subject_id'].astype(str)
    def split(y,sub,fold):
        T=str(90+fold); V=str(101+(fold-10)%8); assert T!=V; return {'train':np.flatnonzero((sub!=T)&(sub!=V)),'val':np.flatnonzero(sub==V),'test':np.flatnonzero(sub==T)}
    def met(l,y,T=1.): return om(l,y,T)|{'macro_f1':f1_score(y,l.argmax(1),labels=np.unique(y),average='macro',zero_division=0)}
    for m in (lcmaf,train): m.load_data,m.subject_split,m.metrics=load,split,met
    return train

if __name__=='__main__':
    if sys.argv[1]=='prepare': prepare(sys.argv[2])
    elif sys.argv[1]=='train': patch().main('', 'pamap2', sys.argv[2], sys.argv[3], sys.argv[4], R/'runs_pamap2')
    else: patch(); sys.argv=['x','',sys.argv[2],'runs_pamap2']; exec(compile(open(R/'calibrate_available.py').read().replace("'calib_confirm'","'calib_pamap2'"),str(R/'calibrate_available.py'),'exec'))
