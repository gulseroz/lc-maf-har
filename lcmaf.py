"""Models, subject-disjoint splits, missing-modality conditions, temperature scaling, and metrics.
"""
import json, math
from itertools import combinations
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

DEV = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
GROUPS = {'uci_har': [[0,1,2],[3,4,5],[6,7,8]], 'wisdm': [[0,1,2],[3,4,5],[6,7,8],[9,10,11]]}

class CNN1D(nn.Module):
    def __init__(s, c, k, h=128, p=.25):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(c,h,7,padding=3), nn.BatchNorm1d(h), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(h,h,5,padding=2), nn.BatchNorm1d(h), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(h,h,3,padding=1), nn.BatchNorm1d(h), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask=None): return s.net(x.transpose(1,2))

class TCNBlock(nn.Module):
    def __init__(s, ch, kernel=5, dilation=1, dropout=.2):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(ch,ch,kernel,padding=dilation*(kernel-1)//2,dilation=dilation,groups=ch),
            nn.Conv1d(ch,ch,1), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout))
    def forward(s, x): return x + s.net(x)

class TCN(nn.Module):
    def __init__(s, c, k, h=128, p=.25, n=4):
        super().__init__()
        s.proj = nn.Sequential(nn.Conv1d(c,h,1), nn.BatchNorm1d(h), nn.GELU())
        s.blocks = nn.Sequential(*[TCNBlock(h,dilation=2**i,dropout=p) for i in range(n)])
        s.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask=None): return s.head(s.blocks(s.proj(x.transpose(1,2))))

class LSTMModel(nn.Module):
    def __init__(s, c, k, h=128, p=.25):
        super().__init__()
        s.lstm = nn.LSTM(c,h//2,num_layers=2,batch_first=True,bidirectional=True,dropout=p)
        s.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask=None): return s.head(s.lstm(x)[0].mean(1))

class TransformerHAR(nn.Module):
    def __init__(s, c, k, h=128, p=.25):
        super().__init__()
        s.proj = nn.Linear(c,h)
        s.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(h,4,2*h,p,batch_first=True,activation='gelu'),2)
        s.head = nn.Sequential(nn.LayerNorm(h), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask=None): return s.head(s.encoder(s.proj(x)).mean(1))

class SEBlock1D(nn.Module):
    def __init__(s, ch, reduction=8):
        super().__init__(); r = max(8, ch//reduction)
        s.fc = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(ch,r,1), nn.GELU(), nn.Conv1d(r,ch,1), nn.Sigmoid())
    def forward(s, x): return x*s.fc(x)

class SepTemporalBlock(nn.Module):
    def __init__(s, ch, kernel, dilation, p):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(ch,ch,kernel,padding=dilation*(kernel-1)//2,dilation=dilation,groups=ch),
            nn.Conv1d(ch,ch,1), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(p), SEBlock1D(ch))
    def forward(s, x): return x + s.net(x)

class AttentionPool1D(nn.Module):
    def __init__(s, ch): super().__init__(); s.score = nn.Conv1d(ch,1,1)
    def forward(s, x): return (x*torch.softmax(s.score(x),-1)).sum(-1)

class Encoder(nn.Module):
    def __init__(s, c, h, p, n, kernel):
        super().__init__()
        s.input_proj = nn.Sequential(nn.Conv1d(c,h,1), nn.BatchNorm1d(h), nn.GELU())
        s.blocks = nn.Sequential(*[SepTemporalBlock(h,kernel,2**i,p) for i in range(n)])
        s.pool = AttentionPool1D(h)
        s.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h,h), nn.GELU(), nn.Dropout(p))
    def forward(s, x): return s.out(s.pool(s.blocks(s.input_proj(x.transpose(1,2)))))

def sample_dropout(mask, p):
    """Drop available modalities with probability p, keeping at least one per sample."""
    keep = mask * (torch.rand_like(mask) >= p)
    none = keep.sum(1) < .5
    pick = F.one_hot((torch.rand_like(mask)*mask).argmax(1), mask.shape[1]).to(mask.dtype)
    return torch.where(none[:,None], pick, keep)

class LCMAFHAR(nn.Module):
    def __init__(s, groups, k, h=128, p=.25, md=.1, var=True, use_mask=True, fusion='hybrid', n=4, kernel=5, mult=2):
        super().__init__(); s.g, s.md, s.var, s.um, s.fusion = groups, md, var, use_mask, fusion
        M = len(groups)
        s.encoders = nn.ModuleList([Encoder(len(g),h,p,n,kernel) for g in groups])
        s.modality_embedding = nn.Parameter(torch.randn(1,M,h)*.02)
        d = {'concat': h*M, 'meanvar': h*(1+var), 'hybrid': h*(2+M+var)}[fusion] + (M if use_mask else 0)
        s.classifier = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,h*mult), nn.GELU(), nn.Dropout(p),
            nn.Linear(h*mult,h), nn.GELU(), nn.Dropout(p), nn.Linear(h,k))
    def forward(s, x, mask):
        if s.training and s.md > 0: mask = sample_dropout(mask, s.md)
        z = torch.stack([e(x[:,:,g]) for g,e in zip(s.g,s.encoders)],1) + s.modality_embedding
        m = mask[...,None]; zm = z*m; den = m.sum(1).clamp_min(1)
        if s.fusion == 'concat': parts = [zm.flatten(1)]
        else:
            mu = zm.sum(1)/den; parts = [mu]
            if s.var: parts.append((((z-mu[:,None])**2)*m).sum(1)/den)
            if s.fusion == 'hybrid': parts += [z.masked_fill(m<.5,-1e4).max(1).values, zm.flatten(1)]
        if s.um: parts.append(mask)
        return s.classifier(torch.cat(parts,1))

BASE = {'cnn1d': CNN1D, 'tcn': TCN, 'lstm': LSTMModel, 'transformer': TransformerHAR}

def load_data(root, ds):
    z = np.load(Path(root)/f'data/processed/{ds}_processed.npz', allow_pickle=True)
    return z['X'].astype(np.float32), z['y'].astype(np.int64), z['subject_id'].astype(str)

def subject_split(y, sub, seed, val=.15, test=.2, trials=300):
    n = y.max()+1; idx = np.arange(len(y)); best = None; score = np.inf
    prop = lambda i: np.bincount(y[i],minlength=n)/len(i)
    for t in range(trials):
        rs = seed + 9973*t
        trv, te = next(GroupShuffleSplit(1,test_size=test,random_state=rs).split(idx,y,sub))
        a, b = next(GroupShuffleSplit(1,test_size=val/(1-test),random_state=rs+123).split(trv,y[trv],sub[trv]))
        tr, va = trv[a], trv[b]; p, q, r = prop(tr), prop(va), prop(te)
        if (p==0).any(): continue
        s = abs(p-q).sum()+abs(p-r).sum()+10*(q==0).any()+10*(r==0).any()
        if s < score: score, best = s, {'train': tr, 'val': va, 'test': te}
    return best

def norm_stats(X, tr):
    f = X[tr].reshape(-1,X.shape[-1]).astype(np.float64); m, s = f.mean(0), f.std(0)
    return m.astype(np.float32), np.where(s<1e-6,1,s).astype(np.float32)

def conditions(ds, mean, std):
    """All deterministic conditions: clean, single (two fills), and pairwise (mean fill)."""
    G = GROUPS[ds]; zero = -mean/std; out = [('clean',(),None)]
    for i in range(len(G)): out += [(f'single_{i}_mean',(i,),None), (f'single_{i}_zero',(i,),zero)]
    return out + [(f'pair_{i}_{j}_mean',(i,j),None) for i,j in combinations(range(len(G)),2)]

@torch.no_grad()
def predict(model, X, ds, drop=(), fill=None, bs=1024):
    model.eval(); G = GROUPS[ds]; out = []
    for i in range(0,len(X),bs):
        x = X[i:i+bs].clone(); mask = torch.ones(len(x),len(G),device=x.device)
        for g in drop:
            x[:,:,G[g]] = 0. if fill is None else torch.as_tensor(fill[G[g]],device=x.device)
            mask[:,g] = 0
        out.append(model(x,mask).float().cpu())
    return torch.cat(out).numpy()

def fit_temperature(logits, y):
    t = torch.zeros(1,requires_grad=True); L, Y = torch.tensor(logits), torch.tensor(y)
    opt = torch.optim.LBFGS([t],lr=.05,max_iter=200)
    def c(): opt.zero_grad(); l = F.cross_entropy(L/t.exp(),Y); l.backward(); return l
    opt.step(c); T = float(t.exp())
    return T if F.cross_entropy(L/T,Y) < F.cross_entropy(L,Y) else 1.

def metrics(logits, y, T=1.):
    z = logits/T; z = z-z.max(1,keepdims=True); p = np.exp(z); p /= p.sum(1,keepdims=True)
    c, ok = p.max(1), p.argmax(1)==y; b = np.clip(np.ceil(c*15).astype(int)-1,0,14)
    ece = sum((b==i).mean()*abs(ok[b==i].mean()-c[b==i].mean()) for i in range(15) if (b==i).any())
    top = np.argsort(-c)[:math.ceil(.9*len(y))]
    return dict(macro_f1=f1_score(y,p.argmax(1),average='macro',zero_division=0), acc=ok.mean(), ece=ece,
        nll=-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean(), acc90=ok[top].mean())
