"""Train one model on one subject-wise split and evaluate it under missing modalities.

usage: python train.py ROOT DATASET MODEL SEED VARIANT OUT
VARIANT: base  = fixed baseline recipe, no modality dropout
         md    = fixed baseline recipe + input modality dropout at the LC-MAF-HAR rate
         mdt   = md + the tuned LC-MAF-HAR training recipe
         tuned = LC-MAF-HAR with its tuned recipe (model lc_maf_har only)
Model selection uses clean validation macro-F1 only. Temperature is fitted on clean validation logits.
"""
import sys, json, time, os
import lcmaf
from lcmaf import *
DEV = lcmaf.DEV = os.environ.get('HAR_DEVICE', lcmaf.DEV)
TUNED = {
 'uci_har': dict(lr=0.001102808858329729, wd=0.0019496105094485077, bs=64, clip=2.986194034328728, ls=0.00013636187764065784,
                 md=0.21598952405718042, dropout=0.12217719129474408, kernel=5, fusion='concat'),
 'wisdm': dict(lr=0.0018258230439200246, wd=0.0007365344466688367, bs=64, clip=2.804685587557792, ls=0.018485445552552705,
               md=0.2372213843133333, dropout=0.12276805754484783, kernel=3, fusion='meanvar')}

def augment(x):
    """Window augmentation, applied to normalized training windows."""
    B, T, C = x.shape; u = lambda p: (torch.rand(B,1,1,device=x.device) < p).float()
    x = x + u(.5)*.02*torch.randn_like(x)
    a = u(.3); x = x*(1-a+a*(1+.05*torch.randn(B,1,C,device=x.device)))
    L = max(1,int(.05*T)); st = torch.randint(0,T-L,(B,1,1),device=x.device); t = torch.arange(T,device=x.device)[None,:,None]
    return x*(1-u(.2)*((t>=st)&(t<st+L)).float())

class BiLSTM2(nn.Module):
    """Same network as LSTMModel, with the inter-layer dropout written out. nn.LSTM(dropout>0) trains poorly on MPS."""
    def __init__(s, c, k, h=128, p=.25):
        super().__init__()
        s.l1 = nn.LSTM(c,h//2,batch_first=True,bidirectional=True); s.l2 = nn.LSTM(h,h//2,batch_first=True,bidirectional=True)
        s.drop = nn.Dropout(p); s.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask=None): return s.head(s.l2(s.drop(s.l1(x)[0]))[0].mean(1))
BASE['lstm'] = BiLSTM2

def main(root, ds, name, seed, var, out, max_epochs=70):
    seed = int(seed); path = Path(out)/f'{ds}_{name}_{var}_seed{seed}.json'
    if path.exists(): return print('exists', path)
    X, y, sub = load_data(root, ds); sp = subject_split(y, sub, seed); m, s = norm_stats(X, sp['train'])
    assert not (set(sub[sp['train']]) & set(sub[sp['test']])) and not (set(sub[sp['val']]) & set(sub[sp['test']]))
    np.random.seed(seed); torch.manual_seed(seed)
    K, T, G = int(y.max()+1), TUNED[ds], GROUPS[ds]
    D = {k: torch.tensor((X[i]-m)/s, device=DEV) for k,i in sp.items()}; Y = torch.tensor(y[sp['train']], device=DEV)
    tuned = var in ('mdt','tuned'); md = T['md'] if var in ('md','mdt') else 0.
    if name == 'lc_maf_har':
        model = LCMAFHAR(G,K,128,T['dropout'],T['md'],True,True,T['fusion'],5,T['kernel'],1)
    else: model = BASE[name](X.shape[-1],K)
    model.to(DEV); lr, wd, bs, clip = (T['lr'],T['wd'],T['bs'],T['clip']) if tuned else (5e-4,1e-4,256,1.)
    cnt = np.maximum(np.bincount(y[sp['train']],minlength=K),1).astype(np.float32); w = np.sqrt(cnt.sum()/cnt); w = torch.tensor(w/w.mean(),device=DEV,dtype=torch.float32)
    def crit(l, t):
        if tuned: return F.cross_entropy(l,t,label_smoothing=T['ls'])
        ce = F.cross_entropy(l,t,weight=w,reduction='none',label_smoothing=.05); return (((1-torch.exp(-ce))**1.5)*ce).mean()
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=70,eta_min=lr*.05)
    best, bad, state, t0, n = -1, 0, None, time.time(), len(Y); hist = []
    for ep in range(max_epochs):
        model.train(); perm = torch.randperm(n).to(DEV)
        for i in range(0,n,bs):
            j = perm[i:i+bs]
            if len(j) < 2: continue
            x = augment(D['train'][j]); mask = torch.ones(len(j),len(G),device=DEV)
            if md:
                mask = sample_dropout(mask,md)
                for g,c in enumerate(G): x[:,:,c] = x[:,:,c]*mask[:,g,None,None]
            opt.zero_grad(set_to_none=True); crit(model(x,mask),Y[j]).backward()
            nn.utils.clip_grad_norm_(model.parameters(),clip); opt.step()
        sch.step(); f = metrics(predict(model,D['val'],ds),y[sp['val']])['macro_f1']; hist.append(round(float(f),4))
        if f > best: best, bad, state = f, 0, {k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10: break
    train_sec = time.time()-t0; model.load_state_dict(state)
    temp = fit_temperature(predict(model,D['val'],ds),y[sp['val']]); res = {}
    for c,drop,fill in conditions(ds,m,s):
        L = predict(model,D['test'],ds,drop,fill); a = metrics(L,y[sp['test']]); b = metrics(L,y[sp['test']],temp)
        res[c] = {k: float(v) for k,v in a.items()} | {'ece_ts': float(b['ece']), 'nll_ts': float(b['nll']), 'acc90_ts': float(b['acc90'])}
    Path(out).mkdir(parents=True,exist_ok=True)
    torch.save({k:v.cpu() for k,v in state.items()}, path.with_suffix('.pt'))
    json.dump(dict(dataset=ds,model=name,variant=var,seed=seed,best_val=float(best),epochs=len(hist),val_history=hist,temperature=temp,
        train_sec=train_sec,n_params=sum(p.numel() for p in model.parameters()),device=DEV,results=res),open(path,'w'),indent=1)
    mean = np.mean([v['macro_f1'] for k,v in res.items() if k!='clean' and k.endswith('mean')])
    print(f'{ds} {name} {var} {seed}: clean {res["clean"]["macro_f1"]:.4f} missing(mean-fill) {mean:.4f} epochs {len(hist)} {train_sec:.0f}s',flush=True)

if __name__ == '__main__': main(*sys.argv[1:7])
